"""Finite patch guides for successive length and diagonal folds (docs/02-tasks §52.8)."""
import numpy as np
import warp as wp


@wp.kernel
def guide(modes:wp.array[int],anchors:wp.array[wp.vec3],ticks:wp.array[int],
          times:wp.array[float],axis:wp.array[wp.vec3],origin:wp.array[wp.vec3],dt:float,
          q0:wp.array[wp.vec3],q1:wp.array[wp.vec3],v0:wp.array[wp.vec3],v1:wp.array[wp.vec3],
          flags:wp.array[wp.int32]):
    k=wp.tid();t=float(ticks[0])*dt
    mode=modes[k]
    if mode>0 and t<times[2]:
        p=anchors[k]
        target=p
        if mode==2:
            u=wp.clamp((t-times[0])/(times[1]-times[0]),0.0,1.0)
            s=u*u*u*(10.0+u*(-15.0+6.0*u))
            target=origin[0]+wp.quat_rotate(wp.quat_from_axis_angle(axis[0],wp.pi*s),p-origin[0])
        vel=(target-q0[k])/dt
        q0[k]=target;q1[k]=target;v0[k]=vel;v1[k]=vel;flags[k]=0
    else:
        flags[k]=1


@wp.kernel
def advance(ticks:wp.array[int]):
    ticks[0]+=1


def schedule(cfg):
    w,h=cfg['size_m'];g=cfg['collision_thickness_m'];z=g/2+.0001
    return [
        dict(name='square',start=1.,end=6.,release=8.,axis=[-1.,0.,0.],origin=[0.,0.,z+g/2],
             move=[[-w/2,-h/2],[w/2,-h/2]],hold=[[-w/2,h/2],[w/2,h/2]]),
        dict(name='large_triangle',start=9.,end=14.,release=16.,axis=[-1.,-1.,0.],origin=[-w/2,0.,z+1.5*g],
             move=[[w/2,0.]],hold=[[-w/2,w]]),
        dict(name='small_triangle',start=17.,end=22.,release=24.,axis=[1.,-1.,0.],origin=[-w/2,w,z+3.5*g],
             move=[[w/2,w]],hold=[[-w/2,0.]])
    ]


def patches(q,fold,radius):
    modes=np.zeros(len(q),np.int32)
    if fold['name']=='square':
        end=abs(fold['move'][0][1])
        modes[q[:,1]>end-.012]=1
        modes[q[:,1]<-end+.012]=2
        for x,_ in fold['move']:
            modes[np.linalg.norm(q[:,:2]-[x,.015],axis=1)<.012]=1
        return modes
    if fold['name']=='large_triangle':
        w=fold['hold'][0][1];x,y=q[:,0],q[:,1];s=x+w/2-y
        modes[((x<-w/2+.014)|(y>w-.014))&(s<-.025)]=1
        modes[((x>w/2-.014)|(y<.025))&(s>.035)]=2
        for xy in [[-w/2+.008,.035],[w/2-.035,w-.008]]:
            modes[np.linalg.norm(q[:,:2]-xy,axis=1)<.012]=1
        return modes
    if fold['name']=='small_triangle':
        w=fold['move'][0][1];x,y=q[:,0],q[:,1];s=x+y-w/2
        diagonal=np.abs(y-x-w/2)<.018
        modes[((x<-w/2+.018)|diagonal)&(s<-.075)]=1
        modes[((y>w-.018)|diagonal)&(s>.075)]=2
        return modes
    for name,mode in [('hold',1),('move',2)]:
        for xy in fold[name]:
            d=np.linalg.norm(q[:,:2]-xy,axis=1)
            selected=d<radius
            if selected.sum()<2:
                raise RuntimeError(f'{fold["name"]} {name} corner {xy} missed: nearest {d.min():.4f} m')
            modes[selected]=mode
    return modes
