"""Physical drape/release contract for the square towel (tasks §52.2)."""
import numpy as np
import pytest
import warp as wp
import newton
from deps.daily_cloth import cloth_mesh_material,cloth_contact_material,reciprocal_edge_filter,NX,NY
from tasks.daily_manipulation.cloth import ClothCfg
from tasks.audio_soft.sheet_geometry import grid_mesh,mesh_edges


def test_alternating_square_resolves_both_diagonals_without_changing_material_area():
    from deps.daily_cloth import square_mesh
    x,y=np.meshgrid(np.linspace(-.185,.185,33),np.linspace(-.185,.185,33),indexing='ij')
    q,faces=square_mesh(x,y,np.zeros_like(x),'alternating')
    edges={tuple(sorted(edge)) for edge in mesh_edges(faces)}
    for i in range(32):
        assert tuple(sorted((i*33+i,(i+1)*33+i+1))) in edges
        assert tuple(sorted((i*33+32-i,(i+1)*33+31-i))) in edges
    areas=np.cross(q[faces[:,1]]-q[faces[:,0]],q[faces[:,2]]-q[faces[:,0]])[:,2]/2
    assert (areas>0.).all() and areas.sum()==pytest.approx(.37**2)
    old,old_faces=grid_mesh(x,y,np.zeros_like(x))
    same,same_faces=square_mesh(x,y,np.zeros_like(x))
    assert np.array_equal(same,old) and np.array_equal(same_faces,old_faces)


def test_alternating_mesh_is_distinguishable_in_recorded_geometry():
    from tasks.daily_manipulation.cloth import ClothTask
    uniform=ClothTask(ClothCfg()).spec
    alternating=ClothTask(ClothCfg(cloth_triangulation='alternating')).spec
    assert uniform.geometry_hash()!=alternating.geometry_hash()


def test_grid_configuration_keeps_geometry_and_observation_dimensions_in_sync():
    from tasks.daily_manipulation.cloth import ClothTask,OFFSET
    refined=ClothCfg(cloth_grid_size=65)
    original=ClothCfg()
    specs=[]
    for cfg,size in ((original,33),(refined,65)):
        spec=ClothTask(cfg).spec;specs.append(spec)
        dimension=OFFSET+6*size**2
        assert cfg.observations.privileged.scene_state.params['term_dim']==dimension
        assert next(g.dim for g in spec.observations.groups if g.name=='privileged')==dimension
        assert spec.metadata['particle_count']==size**2
        assert spec.metadata['mesh_grid']==[size,size]
        assert spec.metadata['particle_position_slice']==[OFFSET,OFFSET+3*size**2]
        assert spec.metadata['particle_velocity_slice']==[OFFSET+3*size**2,dimension]
    assert specs[0].geometry_hash()!=specs[1].geometry_hash()


@pytest.mark.parametrize('size',[32,64,129,33.,True])
def test_unsupported_cloth_grid_is_rejected(size):
    with pytest.raises(ValueError,match='Cloth grid size'):
        ClothCfg(cloth_grid_size=size)


@pytest.mark.parametrize('field,value',[
    ('cloth_stretch_stiffness',0.),('cloth_area_stiffness',0.),('cloth_bend_stiffness',-1.),
    ('cloth_stretch_damping',float('nan')),('cloth_bend_damping',-1.),
    ('cloth_stiffness_multiplier',float('inf')),('mass_multiplier',0.)])
def test_invalid_material_is_rejected_before_build(field,value):
    with pytest.raises(ValueError,match='Cloth mass/stiffness'):
        ClothCfg(**{field:value})


def test_shear_can_soften_without_reducing_area_resistance():
    base=cloth_mesh_material(ClothCfg())
    softened=cloth_mesh_material(ClothCfg(cloth_stretch_stiffness=50.))
    assert softened['tri_ke']==base['tri_ke']/10
    assert softened['tri_ka']==base['tri_ka']
    area=cloth_mesh_material(ClothCfg(cloth_area_stiffness=150.))
    assert area['tri_ke']==base['tri_ke']
    assert area['tri_ka']==150.


@pytest.mark.parametrize('value',[-1.,float('nan'),float('inf')])
def test_invalid_contact_damping_is_rejected_before_capture(value):
    with pytest.raises(ValueError,match='Cloth contact damping'):
        ClothCfg(cloth_contact_damping=value)


def test_contact_damping_is_independent_of_elasticity_and_scaled_for_sampling():
    from deps.daily_cloth import cloth_contact_material
    base=ClothCfg(cloth_damping_multiplier=1.2)
    compliant=ClothCfg(cloth_contact_damping=.5,cloth_damping_multiplier=1.2)
    assert cloth_mesh_material(base)==cloth_mesh_material(compliant)
    old=cloth_contact_material(base);new=cloth_contact_material(compliant)
    assert old['soft_contact_kd']==12. and new['soft_contact_kd']==.6
    assert old['soft_contact_ke']==new['soft_contact_ke']
    assert old['soft_contact_mu']==new['soft_contact_mu']


@pytest.mark.slow
def test_square_drapes_without_stretch_and_settles_after_release():
    """Gravity bends a supported sheet; release must not leave a raised stiff shell."""
    wp.init()
    if not wp.is_cuda_available():pytest.skip('Physical cloth regression requires CUDA')
    with wp.ScopedDevice('cuda:0'):
        cfg=ClothCfg()
        x,y=np.meshgrid(np.linspace(-.185,.185,NX),np.linspace(-.185,.185,NY),indexing='ij')
        rest,faces=grid_mesh(x,y,np.full_like(x,.35))
        edges=mesh_edges(faces);lengths=np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1)
        builder=newton.ModelBuilder()
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(ke=2500.,kd=10.,mu=.65))
        builder.add_cloth_mesh(pos=wp.vec3(0.),rot=wp.quat_identity(),vel=wp.vec3(0.),scale=1.,
            vertices=rest,indices=faces.flatten(),**cloth_mesh_material(cfg))
        builder.color(include_bending=True);model=builder.finalize()
        for name,value in cloth_contact_material(cfg).items():setattr(model,name,value)
        free=model.particle_flags.numpy().copy();held=free.copy();held[:NY]=0
        model.particle_flags.assign(held)
        solver=newton.solvers.SolverVBD(model,iterations=32,particle_enable_self_contact=True,
            particle_self_contact_margin=.004,particle_self_contact_gap=.004,
            particle_topological_contact_filter_threshold=2,
            particle_vertex_contact_buffer_size=128,particle_edge_contact_buffer_size=256)
        reciprocal_edge_filter(solver)
        pipeline=newton.CollisionPipeline(model,soft_contact_gap=.00025)
        contacts=pipeline.contacts();control=model.control();a,b=model.state(),model.state()
        def step():
            nonlocal a,b
            for _ in range(80):
                a.clear_forces();b.clear_forces();pipeline.collide(a,contacts)
                solver.step(a,b,control,contacts,1/2400);a,b=b,a
        solver.rebuild_bvh(a)
        with wp.ScopedCapture() as capture:step()
        for state in (a,b):state.particle_q.assign(rest);state.particle_qd.zero_()
        maximum=1.;minimum=.35
        for frame in range(181):
            q=a.particle_q.numpy()
            assert np.isfinite(q).all()
            maximum=max(maximum,float((np.linalg.norm(q[edges[:,0]]-q[edges[:,1]],axis=1)/lengths).max()))
            minimum=min(minimum,float(q[:,2].min()))
            if frame==60:
                assert .35-q[-NY:,2].mean()>.30
                model.particle_flags.assign(free)
            if frame<180:solver.rebuild_bvh(a);wp.capture_launch(capture.graph)
        assert maximum<1.05
        assert minimum>-.0005
        assert np.ptp(q[:,2])<.01
        assert np.sqrt((a.particle_qd.numpy()**2).sum(axis=1).mean())<.005


@pytest.mark.slow
def test_passive_four_layers_remain_stacked_after_landing():
    """Layer contact must not create a crumpled stack without a robot or grasp."""
    from deps.daily_cloth import square_mesh
    wp.init()
    if not wp.is_cuda_available():pytest.skip('Physical cloth regression requires CUDA')
    with wp.ScopedDevice('cuda:0'):
        cfg=ClothCfg(cloth_stretch_stiffness=100.,cloth_bend_stiffness=.0001,
                     cloth_bend_damping=.00005,cloth_contact_damping=.5)
        contact=cloth_contact_material(cfg)
        builder=newton.ModelBuilder()
        # Hold the effective ground damping at 10 N s/m independently of the
        # inter-layer coefficient. There are no prescribed material vertices.
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(
            ke=2500.,kd=20.-contact['soft_contact_kd'],mu=.8))
        x,y=np.meshgrid(np.linspace(-.09,.09,17),np.linspace(-.09,.09,17),indexing='ij')
        for layer in range(4):
            q,faces=square_mesh(x,y,np.full_like(x,.10+.0042*layer),'alternating')
            if layer%2:faces=faces[:,::-1].copy()
            builder.add_cloth_mesh(pos=wp.vec3(0.),rot=wp.quat_identity(),vel=wp.vec3(0.),scale=1.,
                vertices=q,indices=faces.flatten(),**cloth_mesh_material(cfg))
        builder.color(include_bending=True);model=builder.finalize()
        for name,value in contact.items():setattr(model,name,value)
        solver=newton.solvers.SolverVBD(model,iterations=32,integrate_with_external_rigid_solver=True,
            particle_enable_self_contact=True,particle_collision_detection_interval=-1,
            particle_self_contact_margin=.004,particle_self_contact_gap=.004,
            particle_topological_contact_filter_threshold=2,
            particle_vertex_contact_buffer_size=128,particle_edge_contact_buffer_size=256)
        reciprocal_edge_filter(solver)
        pipeline=newton.CollisionPipeline(model,soft_contact_gap=.00025)
        contacts=pipeline.contacts();control=model.control();a,b=model.state(),model.state()
        rest=a.particle_q.numpy().copy();edges=mesh_edges(model.tri_indices.numpy())
        lengths=np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1)
        def step():
            nonlocal a,b
            for _ in range(80):
                a.clear_forces();b.clear_forces();pipeline.collide(a,contacts)
                solver.step(a,b,control,contacts,1/2400);a,b=b,a
        solver.rebuild_bvh(a)
        with wp.ScopedCapture() as capture:step()
        for state in (a,b):state.particle_q.assign(rest);state.particle_qd.zero_()
        for frame in range(121):
            q=a.particle_q.numpy()
            assert np.isfinite(q).all() and q[:,2].min()>-.0005
            assert (np.linalg.norm(q[edges[:,0]]-q[edges[:,1]],axis=1)/lengths).max()<1.05
            if frame<120:solver.rebuild_bvh(a);wp.capture_launch(capture.graph)
        gaps=np.diff(np.sort(q.reshape(4,17,17,3)[:,:,:,2],axis=0),axis=0)
        assert ((gaps>.002)&(gaps<.009)).all(axis=0).mean()>.80
        assert np.ptp(q[:,2])<.020
        assert np.sqrt((a.particle_qd.numpy()**2).sum(axis=1).mean())<.015
