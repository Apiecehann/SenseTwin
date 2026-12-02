"""Independent checks of the settled layer ordering (tasks §52.8)."""
import numpy as np
import warp as wp


@wp.kernel
def layer_query(mesh_id:wp.uint64, points:wp.array[wp.vec3], ids:wp.array[int],
                gap:wp.array[float], examined:wp.array[int]):
    k=wp.tid();p=points[ids[k]]
    query=wp.mesh_query_point(mesh_id,p,.015)
    gap[k]=1.0;examined[k]=0
    if query.result:
        nearest=wp.mesh_eval_position(mesh_id,query.face,query.u,query.v)
        a=wp.mesh_eval_position(mesh_id,query.face,1.0,0.0)
        b=wp.mesh_eval_position(mesh_id,query.face,0.0,1.0)
        c=wp.mesh_eval_position(mesh_id,query.face,0.0,0.0)
        n=wp.normalize(wp.cross(b-a,c-a))
        if n[2]>.7:
            gap[k]=wp.dot(p-nearest,n)
            examined[k]=1


def layers(positions,rest,faces,fps):
    # Exclude the curved fold: these are the interiors of the two material halves.
    lower=faces[np.all(rest[faces,1]>.03,axis=1)]
    ids=np.flatnonzero(rest[:,1]<-.03).astype(np.int32)
    points=wp.array(positions[-1],dtype=wp.vec3)
    mesh=wp.Mesh(points=points,indices=wp.array(lower.flatten(),dtype=wp.int32))
    samples=wp.array(ids,dtype=wp.int32);gap=wp.empty(len(ids),dtype=float);examined=wp.empty(len(ids),dtype=int)
    minimum=1.;crossed=0;total=0
    for f in range(8*fps,len(positions)):
        points.assign(positions[f]);mesh.refit()
        wp.launch(layer_query,len(ids),inputs=[mesh.id,points,samples,gap,examined])
        values=gap.numpy();mask=examined.numpy().astype(bool)
        total+=int(mask.sum());crossed+=int((values[mask]<-.0002).sum())
        if mask.any():minimum=min(minimum,float(values[mask].min()))
    return dict(layer_check_start_s=8.,layer_samples=total,
                min_signed_layer_separation_m=minimum,layer_order_violations=crossed)
