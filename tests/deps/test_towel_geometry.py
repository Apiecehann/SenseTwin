"""Physical size and contact spacing of the 37 by 74 cm towel."""
import json
from pathlib import Path

import numpy as np

from deps.towel_simulation import grid


def test_towel_size_area_and_topology():
    cfg=json.loads(Path('examples/towel_preview/towel.json').read_text())
    q,f=grid(cfg)
    np.testing.assert_allclose(np.ptp(q,axis=0),[.37,.74,0.],atol=1e-7)
    triangles=q[f]
    normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    assert (normal[:,2]>0).all()
    np.testing.assert_allclose(np.linalg.norm(normal,axis=1).sum()/2,.37*.74,rtol=1e-6)
    assert len(q)==63*125
    assert len(f)==2*62*124


def test_contact_separation_is_below_smallest_triangle_altitude():
    cfg=json.loads(Path('examples/towel_preview/towel.json').read_text())
    q,f=grid(cfg);tri=q[f]
    edges=tri[:,[1,2,0]]-tri
    twice_area=np.linalg.norm(np.cross(edges[:,0],-edges[:,2]),axis=1)
    min_altitude=(twice_area/np.linalg.norm(edges,axis=2).max(axis=1)).min()
    # Nearby vertices must not repel their own undeformed material neighbours.
    assert cfg['collision_thickness_m'] < min_altitude
    assert cfg['render_thickness_m'] < cfg['collision_thickness_m']


def test_layer_audit_distinguishes_overlap_from_inverted_layer():
    import warp as wp
    from deps.towel_validation import layers
    cfg=dict(size_m=[.37,.74],grid=[9,17])
    rest,faces=grid(cfg)
    for height,expected_violation in ((.0051,False),(0.,True)):
        q=rest.copy();q[:,2]=.0017
        mask=rest[:,1]<0
        q[mask,1]*=-1;q[mask,2]=height
        with wp.ScopedDevice('cpu'):
            audit=layers(np.repeat(q[None],9,axis=0),rest,faces,1)
        assert audit['layer_samples']>0
        assert bool(audit['layer_order_violations'])==expected_violation
