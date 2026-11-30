"""Negative cases required by the independent task contracts (tasks §52)."""
from types import SimpleNamespace
import pytest
from tasks.daily_manipulation.rigid_mdp import conditions
from tasks.daily_manipulation.rigid_mdp import charger_pins_fit
from deps.charger_assets import PIN_CORNER_RADIUS
import torch
import math
from tasks.daily_manipulation.cloth import cloth_conditions


def rigid(kind):
    cfg=SimpleNamespace(interaction=kind,success_position_tolerance=.004,success_max_object_speed=.01)
    values=dict(position_error=.0001,upright=1.,yaw_cosine=1.,support_force=.9,speed=0.,
        angular_speed=0.,open_ratio=1.,jaw_force=0.,palm_force=0.,tool_clearance=.16,
        lifted=1.,entry_seen=1.,route_seen=1.,invalid=0.,distractor_displacement=0.,geometry_valid=1.)
    return cfg,values


@pytest.mark.parametrize('kind',['charger','mug','pick_place'])
@pytest.mark.parametrize('field,value',[('support_force',0.),('open_ratio',0.),('jaw_force',1.),
    ('palm_force',1.),('tool_clearance',.05),('speed',.2),('lifted',0.),('invalid',1.),('geometry_valid',0.)])
def test_robot_holding_hovering_or_invalid_geometry_cannot_pass(kind,field,value):
    cfg,v=rigid(kind)
    assert all(conditions(cfg,v).values())
    v[field]=value
    assert not all(conditions(cfg,v).values())


def test_hanging_mug_may_tilt_but_requires_handle_on_hook():
    cfg,v=rigid('mug');v.update(upright=.35,yaw_cosine=.35,position_error=.06)
    assert all(conditions(cfg,v).values())
    v['geometry_valid']=0.
    assert not all(conditions(cfg,v).values())


@pytest.mark.parametrize('field,value', [('entry_seen',0.), ('upright',0.),
    ('yaw_cosine',0.), ('position_error',.0005)])
def test_charger_requires_prior_alignment_and_complete_seating(field,value):
    cfg,v=rigid('charger')
    cfg.success_position_tolerance=.0004
    v[field]=value
    assert not all(conditions(cfg,v).values())


@pytest.mark.parametrize('axis',[0,1])
def test_prong_fit_rejects_offset_exceeding_side_clearance(axis):
    rotation=torch.eye(3)[None]
    offset=torch.zeros((1,3))
    offset[0,axis]=.0003
    assert bool(charger_pins_fit(rotation,offset)[0])
    offset[0,axis]=.0005
    assert not bool(charger_pins_fit(rotation,offset)[0])


def test_charger_seating_accepts_rounded_pin_without_approach_history():
    angle = math.radians(1.)
    c, s = math.cos(angle), math.sin(angle)
    rotation = torch.tensor([[[c,-s,0.],[s,c,0.],[0.,0.,1.]]])
    offset = torch.tensor([[0., .000160, 0.]])
    assert not charger_pins_fit(rotation, offset).item()
    rounded = charger_pins_fit(rotation, offset, corner_radius=PIN_CORNER_RADIUS).item()
    assert rounded
    cfg, values = rigid('charger')
    cfg.success_position_tolerance = .0004
    cfg.charger_success_by_seating = True
    values.update(entry_seen=0., geometry_valid=rounded)
    assert all(conditions(cfg, values).values())
    values['position_error'] = .002
    assert not all(conditions(cfg, values).values())
    offset[0, 1] = .00025
    assert not charger_pins_fit(rotation, offset, corner_radius=PIN_CORNER_RADIUS).item()


def test_centred_but_tilted_prongs_cannot_enter():
    angle=math.radians(1.)
    c,s=math.cos(angle),math.sin(angle)
    rotation=torch.tensor([[[c,0.,s],[0.,1.,0.],[-s,0.,c]]])
    assert not bool(charger_pins_fit(rotation,torch.zeros((1,3)))[0])


def test_pick_place_requires_detour_and_preserves_distractor():
    cfg,v=rigid('pick_place');v['route_seen']=0.
    assert not all(conditions(cfg,v).values())
    v.update(route_seen=1.,distractor_displacement=.01)
    assert not all(conditions(cfg,v).values())


def test_detours_accept_both_ends_but_reject_above_and_partially_overlapping_wall():
    from tasks.daily_manipulation.rigid_mdp import detour_side
    from scipy.spatial.transform import Rotation
    cfg=SimpleNamespace(approved_products=True,scene=SimpleNamespace(barrier=SimpleNamespace(
        init_state=SimpleNamespace(pos=(.48,-.015,.08)),spawn=SimpleNamespace(size=(.16,.025,.16)))))
    positions=torch.tensor([[.30,-.015,.11],[.66,-.015,.11],[.48,-.015,.20],
                            [.38,-.015,.11],[.58,-.015,.11],[.30,-.10,.11],[.66,-.015,.15]])
    orientations=torch.eye(3).repeat(len(positions),1,1)
    assert detour_side(cfg,positions,orientations).tolist()==[-1,1,0,0,0,0,0]
    # At 45 degrees, the cube's envelope is wider than its unrotated half-size.
    position=torch.tensor([[.36,-.015,.11]])
    assert detour_side(cfg,position,torch.eye(3)[None]).item()==-1
    rotated=torch.tensor(Rotation.from_euler('z',45,degrees=True).as_matrix(),dtype=torch.float32)[None]
    assert detour_side(cfg,position,rotated).item()==0
    # Geometry follows the actual barrier configuration, not old fixed world thresholds.
    cfg.scene.barrier.init_state.pos=(.58,.185,.08)
    shift=torch.tensor([.10,.20,0.])
    assert detour_side(cfg,positions+shift,orientations).tolist()==[-1,1,0,0,0,0,0]


def cloth():
    return dict(span_y=.37,span_x=.185,height=.03,rms_speed=.001,max_stretch=1.02,
        overlay_error=.008,shape_error=.009,layer_coverage=.95,captures=5,attached=False,
        first_lift=True,second_lift=True,diagonal_seen=True,
        tool_clearance=.16,invalid=False)


@pytest.mark.parametrize('field,value',[('shape_error',.05),('height',.08),('layer_coverage',.5),
    ('overlay_error',.05),('captures',1),('attached',True),('first_lift',False),
    ('second_lift',False),('diagonal_seen',False),
    ('max_stretch',1.3),('tool_clearance',.05),('rms_speed',.2),('invalid',True)])
def test_flat_half_fold_crumple_or_held_cloth_cannot_pass(field,value):
    v=cloth();assert all(cloth_conditions(v).values())
    v[field]=value
    assert not all(cloth_conditions(v).values())


def test_square_towel_requires_two_real_lifts_and_four_layers():
    v=cloth();v.update(captures=2)
    assert all(cloth_conditions(v).values())
    assert 'four_layers' in cloth_conditions(v)
    for key,value in [('captures',1),('first_lift',False),('second_lift',False),
                      ('diagonal_seen',False),('layer_coverage',.5),('attached',True)]:
        assert not all(cloth_conditions({**v,key:value}).values())


def test_diagonal_landing_clearance_does_not_lengthen_the_midfold_span():
    import numpy as np
    from control.daily_cloth import diagonal_arc
    start=np.array([.685,-.185,.024]);end=np.array([.315,.185,.044])
    radius=float(np.linalg.norm(end[:2]-start[:2])/2)
    np.testing.assert_allclose(diagonal_arc(start,end,0.,radius,.020),start,atol=1e-12)
    np.testing.assert_allclose(diagonal_arc(start,end,math.pi,radius,.020),end,atol=1e-12)
    apex=diagonal_arc(start,end,math.pi/2,radius,.020)
    crease=np.array([.5,0.,.024])
    # A rotated unstretched half-diagonal has this material radius. The old
    # linearly added stack allowance stretched it by 10 mm at the apex.
    assert np.linalg.norm(apex-crease)==pytest.approx(radius,abs=1e-12)
    assert apex[2]==pytest.approx(.024+radius,abs=1e-12)


@pytest.mark.parametrize('size',[33,65])
def test_second_fold_pinches_both_material_plies_and_rejects_a_separated_ply(size):
    import numpy as np
    from control.daily_cloth import fold_hand_rotation
    from control.daily_cloth_grasp import two_ply_pickup,ply_labels
    from deps.daily_towel_geometry import fold_map
    labels=ply_labels(size)
    points=np.c_[fold_map(1,size)+[.5,0.],np.where(labels==-1,.026,.024+.004*labels)]
    points[labels==1,0]-=.004
    grid=points.reshape(size,size,3)
    rotation=fold_hand_rotation([-1.,-1.,0.],0.,reverse=True)
    pickup,ids=two_ply_pickup(grid,rotation,.039)
    assert {0,1}.issubset(set(labels[ids]))
    assert .31<pickup[0]<.69 and -.185<pickup[1]<.185
    assert np.ptp(points[ids,2])<.025
    grid.reshape(-1,3)[labels==1,2]+=.06
    with pytest.raises(ValueError,match='No accessible two-ply pinch'):
        two_ply_pickup(grid,rotation,.039)


def test_shared_fold_line_is_not_counted_as_a_second_ply():
    from control.daily_cloth_grasp import ply_labels
    labels=ply_labels().reshape(33,33)
    assert labels[32,32]==labels[0,0]==-1
    assert labels[31,32]==0 and labels[32,31]==1
    # A pinch of the crease plus only one interior still lacks the other ply.
    assert not {0,1}.issubset({int(labels[32,32]),int(labels[32,31])})


@pytest.mark.parametrize('height',[.14,.10,.08])
def test_low_diagonal_preserves_endpoints_and_bounds_the_whole_lift(height):
    import numpy as np
    from control.daily_cloth import diagonal_arc
    start=np.array([.68,-.18,.024]);end=np.array([.32,.18,.040])
    path=np.array([diagonal_arc(start,end,a,height,.016) for a in np.linspace(0,math.pi,501)])
    np.testing.assert_allclose(path[[0,-1]],np.stack([start,end]),atol=1e-12)
    assert path[:,2].min()>=start[2]-1e-12
    assert path[:,2].max()<=start[2]+height+1e-12
    assert np.all(np.diff(path[:,0])<=0) and np.all(np.diff(path[:,1])>=0)
    # The trial-lift checkpoint is reachable even with the shorter vertical arc.
    probe=diagonal_arc(start,end,math.asin(.014/height),height,.016)
    assert probe[2]-start[2]>.0139


def test_cloth_ready_pose_is_not_displaced_or_closed_by_generic_reset_noise():
    from tasks.daily_manipulation.cloth import ClothCfg
    cfg=ClothCfg()
    assert cfg.events.reset_robot.params['position_range']==(0.,0.)
    assert cfg.events.reset_robot.params['velocity_range']==(0.,0.)
    assert cfg.grasp_ready_joint_pos['panda_finger_joint.*']==pytest.approx(.014)


@pytest.mark.parametrize('target,positions,velocities,expected',[
    (.002,[.002,.002],[0.,0.],True),
    (.006,[.0061,.006],[0.,0.],True),
    (.006,[.006,.006],[.002,0.],False),
    (.006,[.006,.008],[0.,0.],False),
    (.002,[.006,.006],[0.,0.],False),
    (.014,[.006,.006],[0.,0.],False),
    (.006,[float('nan'),.006],[0.,0.],False),
])
def test_cloth_capture_waits_for_both_jaws_at_the_requested_width(target,positions,velocities,expected):
    from deps.daily_cloth import grasp_ready
    assert grasp_ready(target,positions,velocities) is expected


@pytest.mark.parametrize('width',[.001,.009,float('nan')])
def test_second_grasp_width_cannot_bypass_the_capture_range(width):
    from tasks.daily_manipulation.cloth import ClothCfg
    with pytest.raises(ValueError,match='Second cloth grasp'):
        ClothCfg(cloth_second_grip_q=width)


def test_misalignment_failure_waits_for_shape_convergence():
    import numpy as np
    from control.daily_cloth import stalled_first_fold
    wrong=np.tile([.065,.070,.063],(90,1))
    assert not stalled_first_fold(wrong[:89])
    assert stalled_first_fold(wrong)
    moving=wrong.copy();moving[:,2]=np.linspace(.10,.063,90)
    assert not stalled_first_fold(moving)
    aligned=np.tile([.020,.020,.010],(90,1))
    assert not stalled_first_fold(aligned)


def test_released_second_fold_rejects_only_a_persistent_wrong_equilibrium():
    import numpy as np
    from control.daily_cloth import stalled_final_fold
    arched=np.tile([.056,.052,.106,.001],(180,1))
    assert not stalled_final_fold(arched[:179])
    assert stalled_final_fold(arched)
    falling=arched.copy();falling[:,2]=np.linspace(.14,.106,180)
    assert not stalled_final_fold(falling)
    moving=arched.copy();moving[:,3]=.010
    assert not stalled_final_fold(moving)
    aligned=np.tile([.012,.015,.025,.001],(180,1))
    assert not stalled_final_fold(aligned)


def test_second_withdrawal_clears_the_finger_length_before_vertical_lift():
    import numpy as np
    from control.daily_cloth import withdrawal_waypoints,fold_hand_rotation
    release=np.array([.31,-.18,.04])
    for direction in ([-1.,-1.,0.],[1.,-1.,0.]):
        for reverse in (False,True):
            rotation=fold_hand_rotation(direction,-np.pi/6,reverse=reverse)
            waypoint,finish=withdrawal_waypoints(release,rotation)
            local=(waypoint-release)@rotation
            assert -local[2]>.054  # Measured finger length, fully extracted.
            assert np.linalg.norm(local[:2])<1.e-10  # No sideways finger sweep.
            np.testing.assert_allclose(finish[:2],waypoint[:2])
            assert finish[2]-release[2]>=.1499 and finish[2]>waypoint[2]>release[2]


def test_extracted_fingers_can_leave_a_waypoint_with_transverse_servo_error():
    import numpy as np
    from control.daily_cloth import fingers_clear,fold_hand_rotation
    release=np.array([.31,-.18,.04])
    rotation=fold_hand_rotation([-1.,-1.,0.],-np.pi/6,reverse=True)
    def point(local):return release+rotation@np.asarray(local)
    assert fingers_clear(point([.006,0.,-.070]),release,rotation)
    assert not fingers_clear(point([0.,0.,-.054]),release,rotation)
    assert not fingers_clear(point([.011,0.,-.070]),release,rotation)
    assert not fingers_clear(point([0.,0.,.070]),release,rotation)
