"""Collection invariants: independent draws, bounded noise and material folds."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from scipy.spatial import ConvexHull
from tools.daily_sampling import quota,sample,MUGS,PLATES,TASKS
from tools.daily_archive import calibration
from control.daily_trajectory import reference,rotation
from deps.daily_towel_geometry import correspondence,overlay_error


def test_pick_route_field_does_not_change_existing_charger_or_mug_layout(monkeypatch):
    import warp as wp
    from tasks.daily_manipulation import rigid_mdp,product_metrics
    class Scene(dict):env_origins=torch.zeros((1,3))
    data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=torch.tensor([[0.,0,0,0,0,0,1.]])),
                         root_com_vel_w=SimpleNamespace(torch=torch.zeros((1,6))))
    values={k:torch.tensor([float(i)]) for i,k in enumerate(rigid_mdp.FIELDS+product_metrics.EXTRA_FIELDS)}
    monkeypatch.setattr(rigid_mdp,'measurements',lambda env:values)
    arrays=[]
    for kind,width,func in (('charger',52,product_metrics.collection_state),('mug',52,product_metrics.collection_state),
                            ('pick_place',53,product_metrics.pick_collection_state)):
        env=SimpleNamespace(cfg=SimpleNamespace(interaction=kind),scene=Scene(specimen=SimpleNamespace(data=data),support=SimpleNamespace(data=data)))
        out=wp.zeros((1,width),dtype=wp.float32,device='cpu');func(env,out)
        arrays.append(wp.to_torch(out).clone())
    assert torch.equal(arrays[0],arrays[1]) and torch.equal(arrays[0],arrays[2][:,:52])
    assert arrays[2][0,-1]==values['actual_route_side'][0]


def test_completed_collection_can_append_towel_without_restarting_accepted_tasks():
    from tools.collect_data import resume_plan
    old=dict(order=['charger','mug','pick_place'],successful_episodes_per_task=2,seed=31)
    episodes=[dict(task=task,index=i) for task in old['order'] for i in range(2)]
    manifest=dict(plan=old,episodes=episodes,attempts=[dict(task='charger',status='accepted')])
    plan={**old,'order':old['order']+['towel']}
    resume_plan(manifest,plan)
    assert manifest['plan']==plan and manifest['episodes'] is episodes and len(episodes)==6
    assert manifest['attempts']==[dict(task='charger',status='accepted')]


def test_collection_extension_rejects_unfinished_reordered_or_changed_draws():
    import pytest
    from tools.collect_data import resume_plan
    old=dict(order=['charger','mug'],successful_episodes_per_task=2,seed=31)
    episodes=[dict(task=task,index=i) for task in old['order'] for i in range(2)]
    for plan,accepted in (({**old,'order':['charger','mug','towel']},episodes[:-1]),
                          ({**old,'order':['mug','charger','towel']},episodes),
                          ({**old,'order':['charger','mug','towel'],'seed':32},episodes)):
        manifest=dict(plan=old,episodes=accepted,attempts=[])
        with pytest.raises(ValueError,match='completed task prefix'):resume_plan(manifest,plan)
        assert manifest['plan'] is old


def test_quotas_and_independent_reproducible_draws():
    for keys in (MUGS,PLATES,list(range(6))):
        q=quota(keys,50);assert sum(q.values())==50
        assert max(q.values())-min(q.values())<=1
    pools=dict(background_id=['a','b'],tabletop_id=['wood','fabric'],curtain_id=['f1','f2'])
    draws=[sample('pick_place',i,i,seed=42,pools=pools,plate=PLATES[i%16]) for i in range(50)]
    assert len({d['seed'] for d in draws})==50
    assert draws[0]==sample('pick_place',0,0,seed=42,pools=pools,plate=PLATES[0])
    assert {d['config']['tabletop_id'] for d in draws}=={'wood','fabric'}
    assert sum(d['config']['route_side']=='left' for d in draws)==25
    assert sum(d['config']['route_side']=='right' for d in draws)==25
    assert sample('pick_place',0,0,seed=42,pools=pools,plate='blue',route_side='right')['config']['route_side']=='right'
    for draw in draws:
        assert np.linalg.norm(np.array(draw['config']['initial_xy'])-[.52,-.17])>=.095
        wrist=draw['cameras'][1]
        assert np.linalg.norm(np.array(wrist['eye'])-[.055,0,.05])<=.00300001
        matrix=np.array(calibration(wrist)['T_parent_camera_opengl'])[:3,:3]
        assert np.allclose(matrix.T@matrix,np.eye(3)) and np.linalg.det(matrix)>.999999


def test_disturbance_is_executed_bounded_and_vanishes_at_contacts():
    env=SimpleNamespace(cfg=SimpleNamespace(seed=31,trajectory_amplitude=.008,trajectory_angle=.08,trajectory_speed=1.2))
    start=torch.tensor([[.4,-.2,.1]]);end=torch.tensor([[.65,.1,.1]])
    measured=start.clone();progress=0.;largest=0.
    goal,unchanged,_=reference(env,start,end,measured+.02,progress)
    assert unchanged==0.
    assert torch.equal(goal,start)
    for _ in range(1000):
        goal,progress,complete=reference(env,start,end,measured,progress)
        delta=env.daily_path_trace[:,3:6]
        largest=max(largest,float(delta.norm()))
        assert float(delta.norm())<=.008001
        assert float(env.daily_path_rotvec.norm())<=.080001
        r=rotation(env,torch.eye(3)[None])
        assert torch.allclose(r@r.transpose(1,2),torch.eye(3)[None],atol=1e-6)
        measured=goal.clone()
        if complete:break
    assert complete and largest>.002
    assert torch.allclose(goal,end,atol=1e-7)
    assert float(env.daily_path_rotvec.norm())<1e-8


def test_appearance_rotation_continues_across_task_boundaries():
    pools=dict(background_id=['a','b','c'],tabletop_id=['w1','w2','w3','w4'],curtain_id=['f1','f2'])
    draws=[sample(TASKS[i//50],i%50,i%50,seed=42,pools=pools,mug='white',peg=0,plate='blue',
                  appearance_index=i) for i in range(200)]
    for first,second in zip(draws,draws[1:]):
        assert all(first['config'][key]!=second['config'][key] for key in pools)
    assert [d['appearance_index'] for d in draws]==list(range(200))


def test_random_scene_cameras_include_the_workpiece_workspace():
    from tools.daily_sampling import camera
    from tools.daily_visibility import SCENE_WORKSPACE,camera_pose,frame_margin
    rng=np.random.default_rng(20261109)
    for _ in range(200):
        c=camera(rng,'scene')
        assert 60<=c['fov_deg']<=68
        assert frame_margin(SCENE_WORKSPACE[None],camera_pose(c)[None],c)[0]>.02


def test_scene_projection_has_known_pinhole_boundaries_and_rejects_behind_camera():
    from tools.daily_visibility import frame_margin,camera_pose
    c=dict(eye=[0,0,0],lookat=[0,0,-1],up=[0,1,0],
           fov_deg=90.,width=800,height=600,clipping_range=[.01,100.])
    pose=camera_pose(c)
    np.testing.assert_allclose(pose,[0,0,0,0,0,0,1],atol=1e-12)
    points=np.array([[0,0,-2],[2,0,-2],[0,1.5,-2],[2.4,0,-2],[0,0,2.]])[:,None,:]
    margin=frame_margin(points,np.tile(pose,(5,1)),c)
    np.testing.assert_allclose(margin[:4],[1,0,0,-.2],atol=1e-12)
    assert np.isneginf(margin[4])
    # Translate both camera and workpiece; projected coordinates are invariant.
    shift=np.array([.3,-.6,1.2]);pose[:3]+=shift
    np.testing.assert_allclose(frame_margin(points+shift,np.tile(pose,(5,1)),c),margin,atol=1e-12)


def test_corner_correction_lifts_without_lengthening_the_span_to_the_crease():
    from control.daily_cloth import alignment_arc
    crease=np.array([.4,.0,.022]);start=np.array([.4,.37,.025]);end=np.array([.42,.36,.08])
    for angle in np.linspace(0,np.pi,41):
        u=(1-np.cos(angle))/2;base=start+(end-start)*u
        target=alignment_arc(start,end,angle,.22,crease)
        np.testing.assert_allclose(np.linalg.norm(target-crease),np.linalg.norm(base-crease),atol=1e-12)
        assert target[2]>=base[2]-1e-12
    np.testing.assert_allclose(alignment_arc(start,end,0,.22,crease),start)
    np.testing.assert_allclose(alignment_arc(start,end,np.pi,.22,crease),end)
    middle=alignment_arc(start,end,np.pi/2,.22,crease)
    assert middle[1]<.30 and middle[2]>.25


def test_mug_angular_disturbance_cannot_accumulate_into_a_turnover():
    from scipy.spatial.transform import Rotation
    from control.daily_hang import bounded_orientation
    env=SimpleNamespace(daily_path_rotvec=torch.tensor([[0.,.08,0.]]))
    measured=np.eye(3);nominal=torch.eye(3)[None]
    for _ in range(300):
        following=bounded_orientation(env,measured,nominal)
        assert Rotation.from_matrix(following@measured.T).magnitude()<=.006001
        assert Rotation.from_matrix(following).magnitude()<=.080001
        measured=following
    assert np.isclose(Rotation.from_matrix(measured).magnitude(),.08,atol=1e-6)
    env.daily_path_rotvec.zero_()
    for _ in range(20):measured=bounded_orientation(env,measured,nominal)
    assert Rotation.from_matrix(measured).magnitude()<1e-7


def test_threaded_mug_loads_from_its_measured_pose_at_an_unreachable_nominal_angle(monkeypatch):
    from scipy.spatial.transform import Rotation
    from control import daily_hang
    from tasks.daily_manipulation import rigid_mdp
    measured=Rotation.from_euler('z',8,degrees=True)
    pose=torch.tensor([[.55,.14,.305,*measured.as_quat()]],dtype=torch.float32)
    class Scene(dict):env_origins=torch.zeros((1,3))
    class Servo:
        def act(self,env,point,rotation,width):return rotation
    scene=Scene(specimen=SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=pose))))
    env=SimpleNamespace(scene=scene,cfg=SimpleNamespace(gripper_closed_q=.002))
    monkeypatch.setattr(daily_hang,'reference',lambda env,start,end,body,progress,**kw:(end,progress,True))
    monkeypatch.setattr(daily_hang,'held_pose_target',lambda servo,env,body,point,rotation:(point,rotation))
    for threaded,offset,expected in ((False,0.,'waypoints'),(True,.02,'waypoints'),(True,.01,'load_rod'),(True,0.,'load_rod')):
        monkeypatch.setattr(rigid_mdp,'measurements',lambda env:dict(support_force=torch.zeros(1),geometry_valid=torch.tensor([threaded])))
        controller=daily_hang.HangController();controller.servo=Servo();controller.grip_ticks=100
        controller.index=3;controller.desired=np.eye(3);controller.initial_rotation=np.eye(3)
        endpoint=pose[0,:3].numpy().copy();endpoint[0]+=offset
        controller.points=[endpoint]*4;controller.waypoint_start=pose[:,:3].clone()
        controller.lower_goal=pose[:,:3].clone();controller.lower_start=float(pose[0,2])
        for _ in range(12):controller.act(env)
        assert controller.phase==expected
        if expected=='load_rod':
            np.testing.assert_allclose(controller.lower_goal.numpy(),pose[:,:3].numpy())
            orientation=controller.act(env)
            np.testing.assert_allclose(orientation[0].numpy(),measured.as_matrix(),atol=1e-6)


def test_square_material_correspondences_preserve_the_two_diagonal_areas():
    from deps.daily_cloth import NX,NY,COUNT
    assert (NX,NY,COUNT)==(33,33,1089)
    for stage,area in [(0,.37**2),(1,.37**2/2),(2,.37**2/4)]:
        xy,groups=correspondence(stage)
        assert np.isclose(ConvexHull(xy).volume,area)
        q=np.c_[xy,np.zeros(len(xy))]
        assert max(overlay_error(q,xy,groups))<1e-10
        if stage==2:
            assert (np.bincount(groups)==4).sum()>100
            squeezed=q.copy();squeezed[:,:2]*=.3
            assert overlay_error(squeezed,xy,groups)[1]>.02
            flat,_=correspondence(0)
            assert overlay_error(np.c_[flat,np.zeros(len(flat))],xy,groups)[0]>.1


def test_square_starts_as_one_connected_flat_sheet():
    from tasks.audio_soft.sheet_geometry import grid_mesh,mesh_edges
    from deps.daily_cloth import NX,NY
    from deps.daily_towel_geometry import fold_map
    xy=fold_map(0).reshape(NX,NY,2)
    q,triangles=grid_mesh(xy[:,:,0],xy[:,:,1],np.full((NX,NY),.024))
    assert len(np.unique(q,axis=0))==1089
    assert np.ptp(q[:,2])==0.
    np.testing.assert_allclose(np.ptp(q[:,:2],axis=0),[.37,.37])
    edges=mesh_edges(triangles)
    # A connected triangulated disk has Euler characteristic one.
    assert len(q)-len(edges)+len(triangles)==1
    assert max(overlay_error(q,*correspondence(1)))>.1


@pytest.mark.parametrize('size',[33,65])
def test_cloth_resolution_preserves_area_and_roundtrips_every_recorded_particle(size):
    import warp as wp
    from tasks.daily_manipulation.cloth import ClothCfg,ClothEnv,cloth_state,OFFSET
    from control.daily_cloth_grasp import ply_labels
    cfg=ClothCfg(cloth_grid_size=size);count=size**2
    ideal,inverse=correspondence(2,size)
    assert ConvexHull(ideal).volume==pytest.approx(.37**2/4)
    assert {0,1}.issubset(set(ply_labels(size)))
    points=np.c_[ideal,np.linspace(.022,.034,count)].astype(np.float32)
    velocities=np.arange(count*3,dtype=np.float32).reshape(count,3)*1e-7
    state=SimpleNamespace(particle_q=wp.array(points,dtype=wp.vec3,device='cpu'),
                          particle_qd=wp.array(velocities,dtype=wp.vec3,device='cpu'))
    env=SimpleNamespace(cfg=cfg,device='cpu',soft=SimpleNamespace(count=count,state=lambda:state),
                        edges=[],cloth_values={},update_particle_visual=lambda:None)
    width=cfg.observations.privileged.scene_state.params['term_dim']
    out=wp.zeros((1,width),dtype=float,device='cpu')
    cloth_state(env,out,term_dim=width)
    recorded=out.numpy().copy()[None]
    state.particle_q.zero_();state.particle_qd.zero_()
    ClothEnv.restore_recorded_observations(env,SimpleNamespace(channel=lambda _:recorded),0)
    np.testing.assert_array_equal(state.particle_q.numpy(),points)
    np.testing.assert_array_equal(state.particle_qd.numpy(),velocities)
    with pytest.raises(ValueError,match='particle count'):
        ClothEnv.restore_recorded_observations(env,SimpleNamespace(channel=lambda _:recorded[:,:,:-6]),0)


@pytest.mark.parametrize('size',[33,65])
def test_cloth_visibility_checks_the_last_particle_of_each_supported_grid(size):
    from tasks.daily_manipulation.cloth import OFFSET
    from tools.daily_visibility import scene_coverage
    count=size**2;state=np.zeros((1,1,OFFSET+6*count))
    points=state[0,0,OFFSET:OFFSET+3*count].reshape(count,3)
    points[:,2]=-2.;points[-1,0]=2.4
    recording=SimpleNamespace(channels={
        'observation/privileged.scene_state':state,
        'diagnostics/daily/camera/scene/pose':np.array([[[0,0,0,0,0,0,1.]]])})
    draw=dict(task='towel',cameras=[dict(name='scene',fov_deg=90,width=800,height=600,clipping_range=[.01,100.])])
    assert scene_coverage(recording,draw)['cropped_frames']==1
    points[-1,0]=0.
    assert scene_coverage(recording,draw)['cropped_frames']==0


def test_daily_diagnostics_are_explicit_only():
    from tools.run_task_recording import diagnostics_for
    assert diagnostics_for('eval',None)==('force',)
    assert diagnostics_for('collect',['force','daily'])==('force','daily')


def test_cloth_fingertip_uses_actual_hand_axis_when_tilted():
    from deps.daily_cloth import finger_tip
    from scipy.spatial.transform import Rotation
    tool=np.array([.5,.2,.1])
    down=np.diag([1.,-1.,-1.])
    np.testing.assert_allclose(finger_tip(tool,down,.054),[.5,.2,.046])
    tilted=Rotation.from_euler('y',-30,degrees=True).as_matrix()@down
    np.testing.assert_allclose(finger_tip(tool,tilted,.054),[.527,.2,.1-.054*np.sqrt(3)/2])


def test_diagonal_tilt_keeps_open_fingertips_at_equal_height():
    from control.daily_cloth import fold_hand_rotation
    for direction in ([1,1,0],[-1,1,0],[-1,-1,0],[1,-1,0]):
        for angle in np.radians([-30,0,30]):
            rotation=fold_hand_rotation(direction,angle)
            tips=np.array([[0,.04,.054],[0,-.04,.054]])@rotation.T
            assert abs(tips[0,2]-tips[1,2])<1e-12
            np.testing.assert_allclose(rotation.T@rotation,np.eye(3),atol=1e-12)
            assert np.linalg.det(rotation)>0


def test_stack_grasp_reaches_bottom_ply_without_capturing_only_fold_ridge():
    from control.daily_cloth import stack_corner
    # The curved ridge is higher than the two locally overlapping plies.
    points=np.array([[0,0,.035],[.012,0,.022],[.012,0,.027],[.1,.1,-.2]])
    point=stack_corner(points,points[0],[1,0,2])
    np.testing.assert_allclose(point,[.012,0,.024])


def test_square_pickup_is_at_the_actual_free_corner():
    from control.daily_cloth import ClothController,fold_hand_rotation
    from deps.daily_towel_geometry import fold_map
    from deps.daily_cloth import NX,NY
    grid=np.c_[fold_map(0),np.full(NX*NY,.024)].reshape(NX,NY,3)
    edge,far,pick=ClothController().first_diagonal(grid)
    np.testing.assert_allclose(edge,[.185,-.185,.024])
    np.testing.assert_allclose(far,[-.185,.185,.024])
    assert np.linalg.norm(pick[:2]-edge[:2])<.015
    assert .024<pick[2]<.028
    local=(grid.reshape(-1,3)-pick)@fold_hand_rotation(far-edge,0.)
    between=(abs(local[:,0])<.012)&(abs(local[:,1])<.003)&(local[:,2]>-.025)&(local[:,2]<.003)
    assert between.sum()>=2


def test_cloth_attachment_excludes_material_outside_inner_jaw_faces():
    from deps.daily_cloth import ClothBinding
    class Array:
        def __init__(self,value):self.value=np.asarray(value)
        def numpy(self):return self.value
        def assign(self,value):self.value=np.asarray(value)
        def zero_(self):self.value[:]=0
    points=np.array([[x,y,z] for z in (.012,.022) for x in (-.01,0,.01)
                     for y in (-.018,-.006,0,.006,.018)]+[[x,0,.032] for x in (-.01,0,.01)])
    cloth=ClothBinding.__new__(ClothBinding)
    cloth.captured=False;cloth.capture_count=0
    cloth.active=Array(np.zeros(len(points),dtype=int));cloth.anchors=Array(np.zeros_like(points))
    cloth.stiffness=Array(np.zeros(len(points)))
    cloth.grip_damping=Array(np.zeros(len(points)))
    cloth.particle_masses=np.full(len(points),4.e-5)
    cloth.cfg=SimpleNamespace(sim=SimpleNamespace(dt=1/600,physics=SimpleNamespace(num_substeps=4)))
    cloth.state=lambda:SimpleNamespace(particle_q=Array(points))
    cloth.update_grasp(np.array([0.,0.,.10,1.,0.,0.,0.]),np.array([0.,0.,.023]),.009,allow_capture=False)
    assert not cloth.captured and not cloth.active.numpy().any()
    cloth.update_grasp(np.array([0.,0.,.10,1.,0.,0.,0.]),np.array([0.,0.,.023]),.009)
    selected=cloth.active.numpy().astype(bool)
    assert cloth.captured and cloth.capture_count==1
    assert selected.sum()==12
    assert np.all(np.abs(points[selected,1])<.009)
    assert np.all(points[selected,2]>.02)
    assert np.any(points[selected,2]>.03)
    assert np.isclose(cloth.stiffness.numpy()[selected].sum(),900.)
    # Opening has already lost the pinch long before the old 18 mm threshold.
    cloth.update_grasp(np.array([0.,0.,.10,1.,0.,0.,0.]),np.array([0.,0.,.023]),.0101)
    assert not cloth.captured and not cloth.active.numpy().any()
    # Small width chatter cannot recapture while the fingers are opening.
    cloth.update_grasp(np.array([0.,0.,.10,1.,0.,0.,0.]),np.array([0.,0.,.023]),.0089)
    assert not cloth.captured and cloth.capture_count==1
    cloth.update_grasp(np.array([0.,0.,.10,1.,0.,0.,0.]),np.array([0.,0.,.023]),.025)
    assert not cloth.captured and not cloth.active.numpy().any()
    # A short edge segment is enough to pinch; one isolated vertex is not.
    points[:]=[.1,.1,.022]
    points[:2]=[[-.005,0,.022],[.005,0,.022]]
    cloth.update_grasp(np.array([0.,0.,.10,1.,0.,0.,0.]),np.array([0.,0.,.023]),.009)
    selected=cloth.active.numpy().astype(bool)
    assert cloth.captured and selected.sum()==2
    assert np.isclose(cloth.stiffness.numpy()[selected].sum(),900.)


def test_diagonal_yaw_branch_preserves_the_physical_fingertip_pair():
    from control.daily_cloth import fold_hand_rotation
    for tilt in (0.,-.25,-np.pi/6):
        forward=fold_hand_rotation([-.37,-.37,0],tilt)
        reverse=fold_hand_rotation([-.37,-.37,0],tilt,reverse=True)
        np.testing.assert_allclose(forward[:,2],reverse[:,2],atol=1e-12)
        tip=np.array([0.,.014,.054])
        opposite=tip.copy();opposite[1]*=-1
        np.testing.assert_allclose(forward@tip,reverse@opposite,atol=1e-12)
        np.testing.assert_allclose(forward@opposite,reverse@tip,atol=1e-12)


def test_handle_must_enclose_the_finite_rod_and_receive_its_load():
    from scipy.spatial.transform import Rotation
    from tasks.daily_manipulation.product_scene import mug_target
    from tasks.daily_manipulation.product_metrics import extend_measurements
    origin=(.48,.1,0.)
    cfg=SimpleNamespace(interaction='mug',mug_variant='white',peg_id=0,
                        scene=SimpleNamespace(support=SimpleNamespace(init_state=SimpleNamespace(pos=origin))))
    centre,matrix,outward,_,_=mug_target(cfg)
    pose=torch.tensor(np.r_[centre,Rotation.from_matrix(matrix).as_quat()],dtype=torch.float32)[None]
    rotation=torch.tensor(matrix,dtype=torch.float32)[None]
    def force(value):return SimpleNamespace(read=lambda:torch.tensor([value]))
    support=SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(
        torch=torch.tensor([origin+(0,0,0,1)],dtype=torch.float32))))
    env=SimpleNamespace(cfg=cfg,scene={'support':support},daily_table=force(0.),
        peg_forces=[force(2. if i==0 else 0.) for i in range(6)])
    result=extend_measurements(env,pose,rotation,{})
    assert result['geometry_valid'].item() and result['actual_peg_id'].item()==0
    env.peg_forces=[force(2. if i==1 else 0.) for i in range(6)]
    result=extend_measurements(env,pose,rotation,{})
    assert result['actual_peg_id'].item()==-1 and result['support_force'].item()==0
    outside=pose.clone();outside[:,:3]+=torch.tensor(outward*.15,dtype=torch.float32)
    assert not extend_measurements(env,outside,rotation,{})['handle_threaded'].item()
    env.daily_table=force(.5)
    assert not extend_measurements(env,pose,rotation,{})['geometry_valid'].item()
