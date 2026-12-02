"""Fixed-mass PBF reference (tasks §22.3); centimetres internally, metres on disk."""
from pathlib import Path
import json,sys,time
import numpy as np
import warp as wp

from sensetwin.paths import REPO_ROOT as root
sys.path.insert(0,str(root))
from sensetwin.envs.pour_audio.liquid_reference.boundary import vessel_distance, rotation_matrix, box_distance

SPACING=(54.432e-6/16384)**(1/3)
H=wp.constant(SPACING*300)
V=wp.constant((SPACING*100)**3)
R=wp.constant(SPACING*50)
DT=wp.constant(1/30/32)
POLY=wp.constant(315/(64*np.pi*(SPACING*300)**9))
SPIKY=wp.constant(-45/(np.pi*(SPACING*300)**6))

@wp.func
def weight(r:wp.vec3):
    a=wp.max(H*H-wp.dot(r,r),0.)
    return POLY*a*a*a

@wp.func
def gradient(r:wp.vec3):
    d=wp.length(r)
    result=wp.vec3(0.)
    if d>1.e-7 and d<H:
        result=SPIKY*(H-d)*(H-d)*r/d
    return result

@wp.func
def project_box(x:wp.vec3,c:wp.vec3,half:wp.vec3,q:wp.quat):
    p=wp.quat_rotate_inv(q,x-c)
    a=wp.vec3(wp.abs(p[0]),wp.abs(p[1]),wp.abs(p[2]))-half
    outside=wp.vec3(wp.max(a[0],0.),wp.max(a[1],0.),wp.max(a[2],0.))
    length=wp.length(outside)
    distance=length+wp.min(wp.max(a[0],wp.max(a[1],a[2])),0.)
    if distance<R:
        normal=wp.vec3(0.)
        if length>1.e-7:
            normal=wp.vec3(wp.sign(p[0])*outside[0],wp.sign(p[1])*outside[1],wp.sign(p[2])*outside[2])/length
        elif a[0]>=a[1] and a[0]>=a[2]:
            normal=wp.vec3(wp.sign(p[0]),0.,0.)
        elif a[1]>=a[2]:
            normal=wp.vec3(0.,wp.sign(p[1]),0.)
        else:
            normal=wp.vec3(0.,0.,wp.sign(p[2]))
        x+=wp.quat_rotate(q,normal)*(R-distance)
    return x

@wp.func
def contact(x:wp.vec3,pose:wp.transform,centres:wp.array(dtype=wp.vec3),halves:wp.array(dtype=wp.vec3),rotations:wp.array(dtype=wp.quat)):
    for j in range(centres.shape[0]):
        c=centres[j]
        q=rotations[j]
        if j<5:
            c=wp.transform_point(pose,c)
            q=wp.mul(wp.transform_get_rotation(pose),q)
        x=project_box(x,c,halves[j],q)
    x[2]=wp.max(x[2],R)
    return x

@wp.func
def swept_contact(old:wp.vec3,x:wp.vec3,pose:wp.transform,previous:wp.transform,
                  centres:wp.array(dtype=wp.vec3),halves:wp.array(dtype=wp.vec3),rotations:wp.array(dtype=wp.quat)):
    for j in range(centres.shape[0]):
        c0=centres[j];c1=centres[j];q0=rotations[j];q1=rotations[j]
        if j<5:
            c0=wp.transform_point(previous,c0);c1=wp.transform_point(pose,c1)
            q0=wp.mul(wp.transform_get_rotation(previous),q0)
            q1=wp.mul(wp.transform_get_rotation(pose),q1)
        p0=wp.quat_rotate_inv(q0,old-c0);p1=wp.quat_rotate_inv(q1,x-c1)
        delta=p1-p0
        length=wp.length(delta)
        if length>1.e-7:
            p0-=delta/length*.0001
            delta=p1-p0
            enter=float(-1.e8);leave=float(1.e8);normal=wp.vec3(0.)
            half=halves[j]+wp.vec3(R)
            for axis in range(3):
                if wp.abs(delta[axis])<1.e-8:
                    if wp.abs(p0[axis])>half[axis]:leave=-1.e8
                else:
                    first=(-half[axis]-p0[axis])/delta[axis]
                    last=(half[axis]-p0[axis])/delta[axis]
                    near=wp.min(first,last);far=wp.max(first,last)
                    if near>enter:
                        enter=near;normal=wp.vec3(0.);normal[axis]=-wp.sign(delta[axis])
                    leave=wp.min(leave,far)
            if enter>=0. and enter<=1. and enter<=leave:
                remainder=(1.-enter)*delta
                p1=p0+enter*delta+remainder-normal*wp.dot(remainder,normal)
                x=c1+wp.quat_rotate(q1,p1)
        x=project_box(x,c1,halves[j],q1)
    x[2]=wp.max(x[2],R)
    return x

@wp.kernel
def predict(x:wp.array(dtype=wp.vec3),v:wp.array(dtype=wp.vec3),old:wp.array(dtype=wp.vec3),
            rest:wp.array(dtype=wp.vec3),n:int,ncup:int,poses:wp.array(dtype=wp.transform),step:wp.array(dtype=int),
            centres:wp.array(dtype=wp.vec3),halves:wp.array(dtype=wp.vec3),rotations:wp.array(dtype=wp.quat)):
    i=wp.tid()
    pose=poses[step[0]]
    before=x[i]
    if i<n:
        old[i]=before
        velocity=v[i]+wp.vec3(0.,0.,-981.)*DT
        previous=poses[wp.max(step[0]-1,0)]
        x[i]=swept_contact(before,before+velocity*DT,pose,previous,centres,halves,rotations)
    elif i<n+ncup:
        x[i]=wp.transform_point(pose,rest[i-n])
        v[i]=(x[i]-before)/DT

@wp.kernel
def multipliers(grid:wp.uint64,x:wp.array(dtype=wp.vec3),lam:wp.array(dtype=float),rho:wp.array(dtype=float),n:int):
    i=wp.tid()
    density=float(0.)
    total=wp.vec3(0.)
    denominator=float(0.)
    for j in wp.hash_grid_query(grid,x[i],H):
        r=x[i]-x[j]
        density+=V*weight(r)
        if i!=j:
            g=V*gradient(r)
            total+=g
            if j<n:denominator+=wp.dot(g,g)
    rho[i]=density
    lam[i]=-wp.max(density-1.,0.)/(denominator+wp.dot(total,total)+.0001)

@wp.kernel
def corrections(grid:wp.uint64,x:wp.array(dtype=wp.vec3),lam:wp.array(dtype=float),delta:wp.array(dtype=wp.vec3),n:int):
    i=wp.tid()
    result=wp.vec3(0.)
    for j in wp.hash_grid_query(grid,x[i],H):
        if j!=i:
            r=x[i]-x[j]
            strength=lam[i]
            if j<n:
                strength+=lam[j]
            result+=strength*V*gradient(r)
    length=wp.length(result)
    if length>.2*H:result*=.2*H/length
    delta[i]=result

@wp.kernel
def apply(x:wp.array(dtype=wp.vec3),delta:wp.array(dtype=wp.vec3),poses:wp.array(dtype=wp.transform),step:wp.array(dtype=int),
          centres:wp.array(dtype=wp.vec3),halves:wp.array(dtype=wp.vec3),rotations:wp.array(dtype=wp.quat)):
    i=wp.tid()
    x[i]=contact(x[i]+delta[i],poses[step[0]],centres,halves,rotations)

@wp.kernel
def velocity(x:wp.array(dtype=wp.vec3),old:wp.array(dtype=wp.vec3),v:wp.array(dtype=wp.vec3)):
    i=wp.tid()
    value=(x[i]-old[i])/DT
    if x[i][2]<=R+.0001:
        tangential=wp.vec3(value[0],value[1],0.)
        speed=wp.length(tangential)
        impulse=wp.max(-v[i][2]+981.*DT,0.)
        if speed>1.e-6: tangential*=wp.max(0.,1.-.3*impulse/speed)
        value=wp.vec3(tangential[0],tangential[1],wp.max(value[2],0.))
    v[i]=value

@wp.kernel
def viscosity(grid:wp.uint64,x:wp.array(dtype=wp.vec3),v:wp.array(dtype=wp.vec3),rho:wp.array(dtype=float),out:wp.array(dtype=wp.vec3),n:int):
    i=wp.tid()
    dv=wp.vec3(0.)
    for j in wp.hash_grid_query(grid,x[i],H):
        density=float(1.)
        if j<n:density=wp.max(rho[j],.2)
        dv+=V*weight(x[i]-x[j])*(v[j]-v[i])/density
    out[i]=v[i]+.005*dv

@wp.kernel
def finish(v:wp.array(dtype=wp.vec3),out:wp.array(dtype=wp.vec3),step:wp.array(dtype=int)):
    i=wp.tid()
    v[i]=out[i]
    if i==0:step[0]+=1

def shell(inner,origin):
    centres=[np.array([0.,0.,-.04])]
    halves=[np.array([inner+.006,inner+.006,.003])]
    for sign in (-1,1):
        centres.extend([np.array([sign*(inner+.003),0,.0015]),np.array([0,sign*(inner+.003),.0015])])
        halves.extend([np.array([.003,inner+.006,.0385]),np.array([inner,.003,.0385])])
    centres=[p+origin for p in centres]
    axes=[np.arange(-inner-.006+SPACING/2,inner+.006,SPACING)]*2+[np.arange(-.043+SPACING/2,.04,SPACING)]
    points=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
    points=points[vessel_distance(points,inner)<0]+origin
    return centres,halves,points

def simulate(job, directory, poses, labels):
    directory = Path(directory)
    task = job['task']
    if task not in ('pour','fill','slosh') or job['fps'] != 30:
        raise ValueError('PBF supports pour, fill and slosh at 30 Hz')
    source = poses[:,labels.index('/World/envs/env_0/AudioSpecimen')].astype(float)
    if len(source) != job['frames'] or not np.isfinite(source).all():
        raise ValueError('PBF requires a complete finite rigid trajectory')
    if not np.allclose(np.linalg.norm(source[:,3:],axis=1),1,atol=1e-5):
        raise ValueError('PBF rigid quaternions must be normalized')
    directory.mkdir(parents=True,exist_ok=True)
    (directory/'audit.json').write_text(json.dumps(dict(status='simulating',frames=[]))+'\n')
    job.update(solver='PBF',note='Independent fixed-mass PBF on recorded rigid motion; not original MPM states')
    np.save(directory/'source.npy',source)
    (directory/'job.json').write_text(json.dumps(job,indent=2)+'\n')
    centres,halves,cup=shell(.025,np.zeros(3));rotations=[[0,0,0,1]]*5
    fixed=[]
    if task in ('pour','fill'):
        c,h,b=shell(.087,np.array([.5,.1,.044]));centres+=c;halves+=h;rotations+=[[0,0,0,1]]*5;fixed.append(b)
    if job['funnel_panels']:
        corners=[]
        for c,h,q in job['funnel_panels']:
            centres.append(c);halves.append(h);rotations.append(q)
            local=np.stack(np.meshgrid(*[[-a,a] for a in h],indexing='ij'),axis=-1).reshape(-1,3)
            corners.append(local@rotation_matrix(np.array(q)).T+c)
        corners=np.concatenate(corners)
        axes=[np.arange(a+SPACING/2,b,SPACING) for a,b in zip(corners.min(0),corners.max(0))]
        points=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
        inside=np.zeros(len(points),dtype=bool)
        for c,h,q in job['funnel_panels']:
            inside|=box_distance((points-c)@rotation_matrix(np.array(q)),np.array(h))<0
        fixed.append(points[inside])
    rng=np.random.default_rng(job['seed'])
    fluid=np.stack(np.meshgrid((np.arange(32)-15.5)*SPACING,(np.arange(32)-15.5)*SPACING,
                 -.037+SPACING/2+np.arange(16)*SPACING,indexing='ij'),axis=-1).reshape(-1,3)
    fluid+=rng.uniform(-.000025,.000025,fluid.shape)
    fluid[:,2]+=.000025
    fluid=fluid@rotation_matrix(source[0,3:]).T+source[0,:3]
    n,ncup=len(fluid),len(cup)
    initial=np.concatenate([fluid,cup@rotation_matrix(source[0,3:]).T+source[0,:3]]+fixed)*100
    transforms=[]
    for frame in range(len(source)):
        a=source[max(0,frame-1)];b=source[frame]
        if a[3:]@b[3:]<0:b=b.copy();b[3:]*=-1
        for substep in range(32):
            t=(substep+1)/32;q=(1-t)*a[3:]+t*b[3:];q/=np.linalg.norm(q)
            transforms.append(np.r_[((1-t)*a[:3]+t*b[:3])*100,q])
    wp.init();wp.set_device('cuda:0')
    x=wp.array(initial,dtype=wp.vec3);v=wp.zeros(len(initial),dtype=wp.vec3)
    rest=wp.array(cup*100,dtype=wp.vec3);old=wp.empty(n,dtype=wp.vec3)
    lam=wp.empty(n,dtype=float);rho=wp.empty(n,dtype=float)
    delta=wp.empty(n,dtype=wp.vec3);out=wp.empty(n,dtype=wp.vec3)
    poses=wp.array(np.array(transforms),dtype=wp.transform);step=wp.zeros(1,dtype=int)
    centres=wp.array(np.array(centres)*100,dtype=wp.vec3);halves=wp.array(np.array(halves)*100,dtype=wp.vec3)
    rotations=wp.array(rotations,dtype=wp.quat)
    grid=wp.HashGrid(128,128,128);grid.reserve(len(initial));grid.build(x,float(H))
    wp.load_module(device='cuda:0')
    with wp.ScopedCapture() as capture:
        for _ in range(32):
            wp.launch(predict,len(initial),[x,v,old,rest,n,ncup,poses,step,centres,halves,rotations])
            for _ in range(4):
                grid.build(x,float(H))
                wp.launch(multipliers,n,[grid.id,x,lam,rho,n])
                wp.launch(corrections,n,[grid.id,x,lam,delta,n])
                wp.launch(apply,n,[x,delta,poses,step,centres,halves,rotations])
            wp.launch(velocity,n,[x,old,v])
            wp.launch(viscosity,n,[grid.id,x,v,rho,out,n])
            wp.launch(finish,n,[v,out,step])
    points_dir=directory/'particles';points_dir.mkdir(exist_ok=True)
    started=time.monotonic();records=[]
    for frame in range(len(source)):
        wp.capture_launch(capture.graph)
        points=x.numpy()[:n]/100
        assert np.isfinite(points).all()
        np.savez_compressed(points_dir/f'{frame+1:04d}.npz',points=points)
        local=(points-source[frame,:3])@rotation_matrix(source[frame,3:])
        side=float(np.maximum(abs(local[:,:2])-.025,0).max());floor=float(max(0,-.037-local[:,2].min()))
        received=((abs(points[:,0]-.5)<.087)&(abs(points[:,1]-.1)<.087)&(points[:,2]>.007)&(points[:,2]<.084)).mean()
        records.append(dict(frame=frame+1,side_m=side,floor_m=floor,received=float(received),rho_quantiles=np.quantile(rho.numpy(),[0,.5,.99,1]).tolist()))
        if frame%30==0:print(task,frame+1,'seconds',round(time.monotonic()-started,1),'last',records[-1],flush=True)
    (directory/'audit.json').write_text(json.dumps(dict(status='particles_simulated',particles=n,boundary_particles=len(initial)-n,
        volume_m3=n*SPACING**3,seconds=time.monotonic()-started,frames=records),indent=2)+'\n')

if __name__=='__main__':
    job_path=Path(sys.argv[1]).resolve()
    job=json.loads(job_path.read_text())
    data=np.load(job_path.parent/'rigid.npz')
    simulate(job,job_path.parent,data['poses'],data['labels'].tolist())
