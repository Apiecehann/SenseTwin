"""Newton cloth with temporary corner-patch folding guides (docs/02-tasks §52.8)."""
import json
import time
from pathlib import Path

import numpy as np
import warp as wp
import newton
from sensetwin.envs.daily_manipulation.towel.folds import guide, advance, patches, schedule


def grid(cfg):
    nx,ny=cfg['grid'];w,h=cfg['size_m']
    x,y=np.meshgrid(np.linspace(-w/2,w/2,nx),np.linspace(-h/2,h/2,ny),indexing='ij')
    z=cfg.get('collision_thickness_m',.0034)/2+.0001
    q=np.stack((x,y,np.full_like(x,z)),axis=-1).reshape(-1,3).astype(np.float32)
    faces=[]
    for i in range(nx-1):
        for j in range(ny-1):
            a=i*ny+j
            if (i+j)%2:faces.extend(((a,a+ny,a+1),(a+1,a+ny,a+ny+1)))
            else:faces.extend(((a,a+ny,a+ny+1),(a,a+ny+1,a+1)))
    return q,np.asarray(faces,np.int32)


def simulate(cfg,out,resume=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    wp.init();wp.set_device(cfg['device']);np.random.seed(cfg['seed'])
    rest,faces=grid(cfg);nx,ny=cfg['grid'];thickness=cfg['collision_thickness_m']
    folds=schedule(cfg)
    if cfg.get('fold_sequence')!='length-diagonal-diagonal':
        folds=folds[:1];folds[0].update(end=8.,release=10.)
    builder=newton.ModelBuilder()
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(
        ke=cfg['table_contact_stiffness'],kd=.1,mu=cfg['table_friction']))
    builder.add_cloth_mesh(pos=wp.vec3(0.),rot=wp.quat_identity(),scale=1.,vertices=rest,
        indices=faces.flatten(),vel=wp.vec3(0.),density=cfg['density_kg_m2'],
        tri_ke=cfg['stretch_stiffness'],tri_ka=cfg['stretch_stiffness'],tri_kd=.005,
        edge_ke=cfg['bend_stiffness'],edge_kd=.002,particle_radius=thickness/2)
    builder.color(include_bending=True);model=builder.finalize()
    model.soft_contact_ke=cfg['contact_stiffness'];model.soft_contact_kd=.1;model.soft_contact_mu=cfg['friction']
    solver=newton.solvers.SolverVBD(model,iterations=cfg['iterations'],
        rigid_contact_k_start=cfg['table_contact_stiffness'],particle_enable_self_contact=True,
        particle_self_contact_margin=thickness,particle_self_contact_gap=thickness*.75,
        particle_rest_shape_contact_exclusion_radius=cfg.get('rest_contact_exclusion_m',0.),
        particle_vertex_contact_buffer_size=128,particle_edge_contact_buffer_size=256)
    state0,state1=model.state(),model.state();control=model.control()
    pipeline=newton.CollisionPipeline(model);contacts=pipeline.contacts()
    modes=wp.zeros(len(rest),dtype=int);anchors=wp.array(rest,dtype=wp.vec3)
    ticks=wp.zeros(1,dtype=int);times=wp.zeros(3,dtype=float)
    axis=wp.zeros(1,dtype=wp.vec3);origin=wp.zeros(1,dtype=wp.vec3)
    dt=1/(cfg['fps']*cfg['substeps'])
    first_frame=0;previous=None
    if resume:
        previous=np.load(resume);old=previous['positions'];first_frame=len(old)-1
        np.testing.assert_array_equal(previous['rest'],rest)
        state0.particle_q.assign(old[-1]);state1.particle_q.assign(old[-1])
        if 'velocities' in previous:
            state0.particle_qd.assign(previous['velocities'][-1]);state1.particle_qd.assign(previous['velocities'][-1])
        ticks.assign(np.array([first_frame*cfg['substeps']],np.int32))
    def step_frame():
        nonlocal state0,state1
        for _ in range(cfg['substeps']):
            state0.clear_forces()
            wp.launch(guide,len(rest),inputs=[modes,anchors,ticks,times,axis,origin,dt,
                state0.particle_q,state1.particle_q,state0.particle_qd,state1.particle_qd,model.particle_flags])
            pipeline.collide(state0,contacts);solver.step(state0,state1,control,contacts,dt)
            state0,state1=state1,state0
            wp.launch(advance,1,inputs=[ticks])
    assert cfg['substeps']%2==0
    solver.rebuild_bvh(state0)
    with wp.ScopedCapture() as capture:step_frame()
    edges=np.unique(np.sort(np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1),axis=0)
    lengths=np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1)
    snapshots=[];velocities=[];constraints=[];stage=-1;maximum=1.;start=time.monotonic()
    if previous is not None:
        snapshots=list(previous['positions'][:-1])
        oldv=previous['velocities'] if 'velocities' in previous else np.gradient(previous['positions'],1/cfg['fps'],axis=0)
        velocities=list(oldv[:-1])
        stage=sum(first_frame/cfg['fps']>fold['start']-.5 for fold in folds)-1
        maximum=float(np.max(np.linalg.norm(previous['positions'][:,edges[:,0]]-previous['positions'][:,edges[:,1]],axis=-1)/lengths))
    total=round(cfg['duration_s']*cfg['fps'])
    for f in range(first_frame,total+1):
        q=state0.particle_q.numpy();v=state0.particle_qd.numpy()
        if not np.isfinite(q).all():raise RuntimeError('Nonfinite cloth state')
        next_stage=stage+1
        if next_stage<len(folds) and f/cfg['fps']>=folds[next_stage]['start']-.5:
            stage=next_stage;fold=folds[stage]
            np.savez_compressed(out/'checkpoint.npz',positions=np.asarray(snapshots+[q.copy()]),
                velocities=np.asarray(velocities+[v.copy()]),rest=rest,faces=faces)
            mask=patches(q,fold,cfg.get('grip_radius_m',.017));modes.assign(mask);anchors.assign(q)
            if not np.any(mask==1) or not np.any(mask==2):raise RuntimeError('Missing moving or stationary edge guide')
            direction=np.asarray(fold['axis'],np.float32);direction/=np.linalg.norm(direction)
            hinge=np.array(fold['origin'],np.float32)
            hinge[2]=max(hinge[2],.5*(q[mask==2,2].max()+np.quantile(q[mask==1,2],.95)+thickness))
            axis.assign(direction[None]);origin.assign(hinge[None])
            times.assign(np.array([fold['start'],fold['end'],fold['release']],np.float32))
            constraints.append(dict(name=fold['name'],frame=f,moving=int((mask==2).sum()),holding=int((mask==1).sum()),hinge_z_m=float(hinge[2])))
            print('BIND',constraints[-1],flush=True)
        ratio=np.linalg.norm(q[edges[:,0]]-q[edges[:,1]],axis=1)/lengths
        maximum=max(maximum,float(ratio.max()));snapshots.append(q.copy());velocities.append(v.copy())
        if maximum>1.35:
            np.savez_compressed(out/'failed-motion.npz',positions=np.asarray(snapshots),rest=rest,faces=faces)
            raise RuntimeError(f'Excessive edge stretch {maximum:.4f} at frame {f}, edge {edges[ratio.argmax()]}')
        if f%30==0:print(f'SIM {f}/{total} z={q[:,2].min():.5f}..{q[:,2].max():.4f} stretch={maximum:.4f}',flush=True)
        if f<total:
            solver.rebuild_bvh(state0);wp.capture_launch(capture.graph)
    q=np.asarray(snapshots);v=np.asarray(velocities)
    np.savez_compressed(out/'motion.npz',positions=q,velocities=v,rest=rest,faces=faces)
    from scipy.spatial import ConvexHull
    from sensetwin.content.towel_stack import audit
    stages=[]
    for k,fold in enumerate(folds):
        frame=min(total,round((fold['release']+.3)*cfg['fps']))
        hull=ConvexHull(q[frame,:,:2])
        stages.append(dict(name=fold['name'],frame=frame,time_s=frame/cfg['fps'],
            span_m=np.ptp(q[frame],axis=0).tolist(),footprint_area_m2=float(hull.volume),
            nominal_area_m2=cfg['size_m'][0]*cfg['size_m'][1]/2**(k+1),nominal_layers=2**(k+1),
            layer_audit=audit(q[frame],faces,k+1,cfg['size_m'][0])))
    report=dict(solver='Newton SolverVBD',robot=False,config=cfg,frames=len(q),folds=stages,
        wall_seconds=time.monotonic()-start,max_edge_stretch=maximum,
        min_table_clearance_m=float(q[:,:,2].min()-thickness/2),
        final_rms_speed_m_s=float(np.sqrt(np.sum(v[-1]**2,axis=-1).mean())),
        final_span_m=np.ptp(q[-1],axis=0).tolist(),grip_stages=constraints,
        permanent_fixed_vertices=0,resumed_from_checkpoint=bool(resume),rest_size_m=np.ptp(rest,axis=0)[:2].tolist(),
        mass_kg=float(model.particle_mass.numpy().sum()))
    (out/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
