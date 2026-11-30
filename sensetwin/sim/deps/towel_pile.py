"""Bound display pile by nearby cloth and the tabletop, without simulating yarns."""
import numpy as np
import warp as wp


@wp.kernel
def clearance(mesh:wp.uint64,q:wp.array[wp.vec3],normals:wp.array[wp.vec3],
              body_half:float,yarn_radius:float,maximum:float,floor_z:float,caps:wp.array[wp.vec2]):
    k=wp.tid();p=q[k];n=normals[k];pair=wp.vec2(maximum)
    for side in range(2):
        sign=1.0
        if side==1:sign=-1.0
        direction=sign*n
        query=wp.mesh_query_ray(mesh,p+.00005*direction,direction,.02)
        limit=maximum
        if query.result:
            limit=wp.min(limit,.5*(query.t+.00005)-body_half-yarn_radius-.00001)
        if direction[2]<-.1:
            ground=(p[2]-floor_z)/(-direction[2])
            limit=wp.min(limit,ground-body_half-yarn_radius-.00001)
        pair[side]=wp.max(0.0,limit)
    caps[k]=pair


class PileClearance:
    def __init__(self,rest,faces,cfg):
        self.cfg=cfg;self.device=cfg['device']
        self.points=wp.array(rest,dtype=wp.vec3,device=self.device)
        self.normals=wp.empty(len(rest),dtype=wp.vec3,device=self.device)
        self.caps=wp.empty(len(rest),dtype=wp.vec2,device=self.device)
        self.mesh=wp.Mesh(points=self.points,indices=wp.array(faces.ravel(),dtype=int,device=self.device))

    def update(self,points,normals):
        self.points.assign(np.asarray(points,np.float32));self.mesh.refit()
        self.normals.assign(np.asarray(normals,np.float32))
        wp.launch(clearance,len(points),inputs=[self.mesh.id,self.points,self.normals,
            self.cfg['render_thickness_m']/2,self.cfg['terry_yarn_width_m']/2,
            self.cfg['terry_height_m']*1.2,self.cfg.get('floor_z',0.),self.caps],device=self.device)
        return self.caps.numpy()
