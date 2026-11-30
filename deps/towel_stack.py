"""Vertical probes inside each completed footprint; not a full CCD certificate."""
import numpy as np


def vertical_hits(q,faces,xy):
    tri=q[faces].astype(np.float64);a=tri[:,0,:2]
    b=tri[:,1,:2]-a;c=tri[:,2,:2]-a
    det=b[:,0]*c[:,1]-b[:,1]*c[:,0]
    usable=np.abs(det)>1e-12
    tri=tri[usable];a=a[usable];b=b[usable];c=c[usable];det=det[usable]
    hits=[]
    for pt in xy:
        d=pt-a
        u=(d[:,0]*c[:,1]-d[:,1]*c[:,0])/det
        v=(b[:,0]*d[:,1]-b[:,1]*d[:,0])/det
        inside=(u>=0)&(v>=0)&(u+v<=1)
        z=tri[:,0,2]+u*(tri[:,1,2]-tri[:,0,2])+v*(tri[:,2,2]-tri[:,0,2])
        z=np.sort(z[inside])
        # A vertical ray landing precisely on a shared triangle edge is one hit.
        z=z[np.r_[True,np.diff(z)>1e-5]] if len(z) else z
        hits.append(z)
    return hits


def audit(q,faces,stage,width):
    rng=np.random.default_rng(81+stage)
    xy=rng.uniform([-width/2+.035,.035],[width/2-.035,width-.035],(3000,2))
    if stage>=2:xy=xy[xy[:,1]-xy[:,0]-width/2>.035]
    if stage>=3:xy=xy[xy[:,0]+xy[:,1]<width/2-.035]
    xy=xy[:256];hits=vertical_hits(q,faces,xy);expected=2**stage
    counts=np.array([len(z) for z in hits]);gaps=[np.diff(z) for z in hits if len(z)==expected]
    gaps=np.concatenate(gaps) if gaps else np.empty(0)
    return dict(expected_layers=expected,probe_count=len(xy),
                complete_stack_probes=int((counts==expected).sum()),
                complete_stack_fraction=float((counts==expected).mean()),
                hit_count_histogram={str(int(k)):int((counts==k).sum()) for k in np.unique(counts)},
                min_vertical_gap_m=float(gaps.min()) if len(gaps) else None,
                median_vertical_gap_m=float(np.median(gaps)) if len(gaps) else None,
                scope='Static vertical probes inside nominal footprint; excludes folds and outer hems.')
