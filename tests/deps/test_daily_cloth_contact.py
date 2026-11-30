"""Internal contacts cannot accelerate a free towel's centre of mass (§52.2)."""
import numpy as np
import pytest
import warp as wp
import newton
from deps.daily_cloth import cloth_mesh_material,reciprocal_edge_filter
from tasks.daily_manipulation.cloth import ClothCfg
from tasks.audio_soft.sheet_geometry import grid_mesh


@pytest.mark.parametrize('masses',[[1.3369e-5,8.0215e-5],[1.3369e-5,1.3369e-5],[4.e-6]*8])
@pytest.mark.parametrize('dt',[1/2400,1/6000])
def test_corner_grasp_explicit_oscillations_decay(masses,dt):
    from deps.daily_cloth import grasp_coefficients
    masses=np.array(masses);k,c=grasp_coefficients(masses,dt)
    assert 0.<k.sum()<=900.000001
    assert np.allclose(k/masses,(k/masses)[0])
    # Independent semi-implicit Euler characteristic: both poles must decay.
    for mass,elastic,viscous in zip(masses,k,c):
        system=np.array([[1-dt*dt*elastic/mass,dt*(1-dt*viscous/mass)],
                         [-dt*elastic/mass,1-dt*viscous/mass]])
        assert max(abs(np.linalg.eigvals(system)))<1.
        state=np.linalg.matrix_power(system,300)@np.array([.001,0.])
        assert np.linalg.norm(state)<1.e-8


def test_grasp_damper_is_objective_and_force_moment_balanced():
    from deps.daily_cloth_contact import cloth_attachments
    wp.init()
    with wp.ScopedDevice('cpu'):
        q=np.array([[.03,.002,.01],[-.02,0.,.01]],np.float32)
        anchors=q.copy();anchors[:,0]+=.001
        angular=np.array([0.,0.,2.],np.float32)
        # Common rigid rotation has zero relative damper velocity, even when
        # the spring is deflected. Expected forces are purely elastic.
        qd=np.cross(angular,q);stiffness=np.array([100.,200.],np.float32)
        particle_force=wp.zeros(2,dtype=wp.vec3);body_force=wp.zeros(1,dtype=wp.spatial_vector)
        wp.launch(cloth_attachments,2,inputs=[0,wp.array(anchors,dtype=wp.vec3),wp.array([1,1],dtype=int),
            wp.array(stiffness),wp.array([.1,.2],dtype=float),wp.array(q,dtype=wp.vec3),wp.array(qd,dtype=wp.vec3),
            wp.array([wp.transform_identity()],dtype=wp.transform),wp.array([[0.,0.,0.,0.,0.,2.]],dtype=wp.spatial_vector),
            wp.zeros(1,dtype=wp.vec3),particle_force,body_force])
        forces=particle_force.numpy();reaction=body_force.numpy()[0]
        assert np.allclose(forces,stiffness[:,None]*(anchors-q),atol=1.e-6)
        assert np.allclose(forces.sum(0)+reaction[:3],0.,atol=1.e-6)
        assert np.allclose(np.cross(q,forces).sum(0)+reaction[3:],0.,atol=1.e-6)


@pytest.mark.parametrize('velocity',[0.,-.02,.02])
def test_cloth_rigid_reaction_uses_pair_material_and_contact_moment(velocity):
    from deps.daily_cloth_contact import mixed_body_reaction
    # A particle penetrates a plane by 1 mm at a 3 cm moment arm. The
    # independently known Kelvin-Voigt force uses the arithmetic pair means.
    wp.init()
    with wp.ScopedDevice('cpu'):
        ints=lambda values:wp.array(values,dtype=int)
        floats=lambda values:wp.array(values,dtype=float)
        vectors=lambda values:wp.array(values,dtype=wp.vec3)
        pose=wp.array([wp.transform_identity()],dtype=wp.transform)
        twist=wp.zeros(1,dtype=wp.spatial_vector);out=wp.zeros_like(twist)
        wp.launch(mixed_body_reaction,1,inputs=[ints([1]),ints([0]),ints([0]),
            vectors([[.03,0.,0.]]),vectors([[0.,0.,0.]]),vectors([[0.,0.,1.]]),
            vectors([[.03,0.,.001]]),vectors([[0.,0.,velocity]]),floats([.002]),
            pose,pose,twist,vectors([[0.,0.,0.]]),ints([0]),floats([12500.]),floats([320.]),
            floats([.8]),floats([0.]),2500.,10.,.65,.01,1./2400.,out])
        load=.001*(2500.+12500.)/2+max(-velocity,0.)*(10.+320.)/2
        assert np.allclose(out.numpy()[0],[0.,0.,-load,0.,.03*load,0.],atol=1.e-3)


@pytest.mark.slow
def test_folded_cloth_internal_contacts_are_reciprocal_and_balanced():
    from newton._src.solvers.vbd.particle_vbd_kernels import accumulate_self_contact_force_and_hessian
    wp.init()
    with wp.ScopedDevice('cpu'):
        x,y=np.meshgrid(np.linspace(-.04625,.04625,9),np.linspace(-.04625,.04625,9),indexing='ij')
        rest,faces=grid_mesh(x,y,np.zeros_like(x))
        builder=newton.ModelBuilder()
        builder.add_cloth_mesh(pos=wp.vec3(0.),rot=wp.quat_identity(),vel=wp.vec3(0.),scale=1.,
            vertices=rest,indices=faces.flatten(),**cloth_mesh_material(ClothCfg()))
        builder.color(include_bending=True);model=builder.finalize()
        solver=newton.solvers.SolverVBD(model,iterations=1,particle_enable_self_contact=True,
            particle_self_contact_margin=.004,particle_self_contact_gap=.004,
            particle_topological_contact_filter_threshold=2,
            particle_vertex_contact_buffer_size=128,particle_edge_contact_buffer_size=256)
        reciprocal_edge_filter(solver)
        assert reciprocal_edge_filter(solver)==0
        detector=solver.trimesh_collision_detector
        values=detector.edge_filtering_list.numpy();offsets=detector.edge_filtering_list_offsets.numpy()
        excluded={(i,int(j)) for i in range(len(offsets)-1) for j in values[offsets[i]:offsets[i+1]]}
        assert all((j,i) in excluded for i,j in excluded)
        # Fold the square across x=y, then partially about x+y=0. This supplies
        # close layered geometry independently of the controller or simulator.
        q=rest.copy();moving=q[:,0]>q[:,1]
        q[moving,:2]=q[moving,:2][:,::-1];q[moving,2]=.003
        q[np.isclose(rest[:,0],rest[:,1]),2]=.0015
        u=(q[:,0]+q[:,1])/np.sqrt(2);v=(q[:,1]-q[:,0])/np.sqrt(2)
        lifted=u>0.;angle=np.pi/3
        raised=u[lifted]*np.sin(angle)+q[lifted,2]*np.cos(angle)
        u[lifted]=u[lifted]*np.cos(angle)-q[lifted,2]*np.sin(angle)
        q[lifted,2]=raised;q[:,0]=(u-v)/np.sqrt(2);q[:,1]=(u+v)/np.sqrt(2)
        state,other=model.state(),model.state();state.particle_q.assign(q)
        pipeline=newton.CollisionPipeline(model);contacts=pipeline.contacts()
        solver.rebuild_bvh(state);pipeline.collide(state,contacts)
        solver.step(state,other,model.control(),contacts,1/2400)
        forces=wp.zeros(len(q),dtype=wp.vec3);hessians=wp.zeros(len(q),dtype=wp.mat33)
        colors=wp.zeros(len(q),dtype=int)
        wp.launch(accumulate_self_contact_force_and_hessian,solver.particle_self_contact_evaluation_kernel_launch_size,
            inputs=[1/2400,0,state.particle_q,state.particle_q,colors,model.tri_indices,model.edge_indices,
                solver.trimesh_collision_info,.004,2500.,10.,.65,.01,
                solver._self_contact_edge_edge_parallel_epsilon,forces,hessians])
        f=forces.numpy()
        assert np.isfinite(f).all()
        assert np.linalg.norm(f,axis=1).sum()>.01  # Contacts are actually active.
        assert np.linalg.norm(f.sum(0))<1.e-3
        # VBD's contact prepass can adjust its input positions; use the same
        # positions at which the force kernel was evaluated for its moment arm.
        actual=state.particle_q.numpy()
        assert np.linalg.norm(np.cross(actual-actual.mean(0),f).sum(0))<1.e-4
